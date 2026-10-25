//Props que recibirá el componente HeaderLayout
interface HeaderLayoutProps {
    title: string; 
}

export const HeaderLayout = ({ title }: HeaderLayoutProps) => {
    return (
        <div className="flex items-center justify-center">
            <h1 className="font-extrabold font-align-center">
                Control de <span style={{ color: 'var(--primary-color)' }}>
                    {title.toUpperCase()}
                </span>
            </h1>
        </div>
    );
};