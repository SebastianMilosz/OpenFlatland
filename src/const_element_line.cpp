#include "const_element_line.hpp"

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
ConstElementLine::ConstElementLine( const std::string& name, codeframe::Point2D<int>& startPoint, codeframe::Point2D<int>& endPoint ) :
    ConstElement( name ),
    StartPoint( this, "SPoint" , Point2D<int>( startPoint ), cPropertyInfo().Kind( KIND_2DPOINT ).Description("StartPoint") ),
    EndPoint  ( this, "EPoint" , Point2D<int>( endPoint   ), cPropertyInfo().Kind( KIND_2DPOINT ).Description("EndPoint") ),
    m_appliedStart( startPoint ),
    m_appliedEnd( endPoint )
{
    GetDescriptor().Shape = CreateShape( startPoint, endPoint );
    GetDescriptor().BodyDef.position = b2Vec2( (float)startPoint.X()/sDescriptor::PIXELS_IN_METER,
                                               (float)startPoint.Y()/sDescriptor::PIXELS_IN_METER );
    GetDescriptor().BodyDef.type = b2_staticBody;
    GetDescriptor().BodyDef.userData = (void*)this;
    GetDescriptor().FixtureDef.density = 1.f;
    GetDescriptor().FixtureDef.friction = 0.f;
    GetDescriptor().FixtureDef.restitution = 1.f;
    GetDescriptor().FixtureDef.shape = GetDescriptor().Shape;

    UpdateVertices();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
ConstElementLine::ConstElementLine(const ConstElementLine& other) :
    ConstElement( other ),
    StartPoint( this, "SPoint" , Point2D<int>(), cPropertyInfo().Kind( KIND_2DPOINT ).Description("StartPoint") ),
    EndPoint  ( this, "EPoint" , Point2D<int>(), cPropertyInfo().Kind( KIND_2DPOINT ).Description("EndPoint") )
{

}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
ConstElementLine& ConstElementLine::operator=(const ConstElementLine& other)
{
    return *this;
}

/*****************************************************************************/
/**
  * @brief Edge shape relative to the start point (body position)
 **
******************************************************************************/
b2EdgeShape* ConstElementLine::CreateShape( const codeframe::Point2D<int>& startPoint, const codeframe::Point2D<int>& endPoint )
{
    const float w( (float)(endPoint.X() - startPoint.X()) / sDescriptor::PIXELS_IN_METER );
    const float h( (float)(endPoint.Y() - startPoint.Y()) / sDescriptor::PIXELS_IN_METER );

    b2EdgeShape* lineShape = new b2EdgeShape();
    lineShape->SetTwoSided( b2Vec2( 0, 0 ), b2Vec2( w, h ) );
    return lineShape;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ConstElementLine::UpdateVertices()
{
    const Point2D<int>& startPoint = StartPoint.GetConstValue();
    const Point2D<int>& endPoint   = EndPoint.GetConstValue();

    m_line[0].position = sf::Vector2f( (float)startPoint.X(), (float)startPoint.Y() );
    m_line[0].color    = sf::Color::Red;
    m_line[1].position = sf::Vector2f( (float)endPoint.X(), (float)endPoint.Y() );
    m_line[1].color    = sf::Color::Red;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ConstElementLine::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    target.draw( m_line, 2, sf::PrimitiveType::Lines );
}

/*****************************************************************************/
/**
  * @brief Follows edits of the end points (mouse or property editor)
 **
******************************************************************************/
void ConstElementLine::synchronize( b2Body& body )
{
    const Point2D<int>& startPoint = StartPoint.GetConstValue();
    const Point2D<int>& endPoint   = EndPoint.GetConstValue();

    const bool startMoved = (startPoint.X() != m_appliedStart.X()) || (startPoint.Y() != m_appliedStart.Y());
    const bool endMoved   = (endPoint.X()   != m_appliedEnd.X()  ) || (endPoint.Y()   != m_appliedEnd.Y()  );

    if (startMoved || endMoved)
    {
        // Rebuild the edge, a fixture shape can not be changed in place
        while (body.GetFixtureList() != nullptr)
        {
            body.DestroyFixture( body.GetFixtureList() );
        }

        delete GetDescriptor().Shape;
        GetDescriptor().Shape = CreateShape( startPoint, endPoint );
        GetDescriptor().FixtureDef.shape = GetDescriptor().Shape;

        body.SetTransform( b2Vec2( (float)startPoint.X()/sDescriptor::PIXELS_IN_METER,
                                   (float)startPoint.Y()/sDescriptor::PIXELS_IN_METER ), 0.0F );
        body.CreateFixture( &GetDescriptor().FixtureDef );

        m_appliedStart = startPoint;
        m_appliedEnd   = endPoint;
    }

    UpdateVertices();
}
